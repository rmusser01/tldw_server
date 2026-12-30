---
id: TASK-17895
title: 'Remediate Sandbox resilience Important findings (#4764, #4761, #4754, #4750,
  #4749)'
status: Done
labels:
- bugfix
- sandbox
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Batch remediation of 11 live Important findings from retroactive Carbon code reviews of Sandbox PRs #4764, #4761, #4754, #4750, #4749 across store, endpoints/sandbox, policy, streams, snapshots, and limits. ADR required: no — bug fixes and safety hardening within existing Sandbox modules.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All 11 live Important findings across #4764, #4761, #4754, #4750, #4749 fixed with deterministic regression tests
- [x] #2 ruff, mypy, suppression guard, and Bandit pass with 0 new issues
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Remediated all 11 live Important findings across Sandbox PRs #4764, #4761, #4754, #4750, #4749. Verified 44/44 targeted Sandbox tests, direct ruff, ruff/mypy ratchets, suppression guard, and Bandit 0.
Addressed all pre-push review findings: preserved ValueError propagation in SnapshotManager.get_snapshot_info(), updated test_store_postgres_migrations.py for ADD COLUMN IF NOT EXISTS, switched single-flight health probe to dedicated asyncio.Task + single-slot identity-checked public cache with finite TTL guard, caught Exception in Postgres advisory unlock finally, normalized whitespace/workspace_id in index checks, distinguished regular-file vs special-node roots in limits.py, and added tests for valid-pair unlocked preservation, initiator cancellation, TTL cache, and legacy index upgrades. Verified 68/68 pytest, ruff/mypy/guard/Bandit 0.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated all 11 live Important findings across Sandbox PRs #4764, #4761, #4754, #4750, and #4749 with 9 new regression tests (44/44 Sandbox tests pass; ruff/mypy/guard/Bandit 0 new findings).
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
