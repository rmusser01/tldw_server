---
id: TASK-16533
title: RPG - Resolve ChaCha runtime and request-overhead conflicts with dev on PR
  5832
status: In Progress
labels:
- rpg
- chacha
- integration
- ci
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Integrate origin/dev into the current RPG draft, reconcile the pooled owner changes with the shared initialization lifecycle and retain the tests for both. Verify the merged tree and publish on the existing PR for automatic checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Keep dev initialization, timeout and default setup protections together with RPG pooled owner reuse and preserve all branch tests.
- [ ] #2 Verify both resolved files, the automatically merged media worker and targeted integration checks before pushing the draft.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PR https://github.com/rmusser01/tldw_server/pull/5832, TASK-16491 and TASK-15721.1821 through TASK-15721.1823. ADR required: no. Retain the existing PostgreSQL checkout ownership under Docs/ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md. No database architecture change or change to queue policy.
Compared ca8d59c1870 with 598fad18843. The request-overhead and runtime files both conflicted. A new concurrent caller test reproduced duplicate probes against the dev version. The combined implementation now uses the shared probe with dev’s worker-owned initialization and shutdown. Plan Docs/superpowers/plans/2026-12-17-rpg-chacha-dev-integration.md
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
