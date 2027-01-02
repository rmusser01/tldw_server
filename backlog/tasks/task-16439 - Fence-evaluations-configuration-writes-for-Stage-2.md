---
id: TASK-16439
title: Fence evaluations configuration writes for Stage 2
status: In Progress
labels:
- evaluations
- userprofiles
- sqlite
dependencies:
- TASK-13001
references:
- Docs/superpowers/specs/2026-12-10-userprofiles-stage2-split-design.md
- Docs/superpowers/plans/2026-12-10-evaluations-config-fencing-pr1.md
- https://github.com/rmusser01/tldw_server/pull/3696
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Prepare the first successor to PR #3696 against current dev. Fence existing SQLite evaluations configuration writers and caches while preserving current entitlement and quota behavior. Profile callers, startup discovery, and usage accounting are out of scope.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Existing managed stores gain idempotent generation metadata without rewriting grants or creating missing observer stores.
- [x] #2 Default creation, expiry reset, and tier upgrades all use bounded workers and atomic generation-fenced apply; a committed renewal survives a competing reset.
- [x] #3 Independent limiter caches reject stale generations, and cancellation or timeout cannot acknowledge an unverified write.
- [ ] #4 Affected release checks, exact-head independent review, and the proposed ADR are recorded before opening the replacement PR.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Requester approved the four-PR split on 2026-12-10. PR 1 only; leave original #3696 unchanged and do not transfer its Change summary waiver. Planning base: dev abf356d739c46b1eb0c049a28cb9e121322d27c1. The linked plan is written for requester review and execution selection before code changes.
ADR required: yes. Existing proposed Docs/ADR/108-evaluations-config-generation-and-worker-ownership.md in #3696 is the reference; check a free ID before publication and mirror it. Preserve accepted ADR-020, ADR-064 and ADR-120.
Planning baseline: 29 passed, zero skips/errors, in test_evaluation_admission.py, test_user_rate_limiter_minute_exact_and_reset.py and test_no_evaluation_cost_caps.py. Isolated fsrs==6.3.3 and offline tokenizer cache preserved the test network guard; shared venv unchanged. No runtime or test source edited. Bandit not applicable to this docs-only planning commit under ADR-005; required for implementation.
Renumbered due to competing open PRs. Native execution approved. Current base c347e1c797; implemented single-transaction implicit resets, expiring explicit reservations, fresh snapshots instead of redundant cache, bounded subprocesses. Proposed ADR-304 records supervised rollout and storage ownership.
2026-12-11: Candidate f94884a324 on c347e1c797. Independent review found shutdown cleanup cancellation, abandoned reservation recovery, and lock-test synchronization issues. Added regressions, fixed and re-reviewed with no remaining findings. Release run: 159 passed, 15 skipped, 3 failed. Backlog failure during rename resolved (4/4 on committed tree); both opt-in endpoints passed before elevated fixture interruption. PostgreSQL fixture unavailable (13 cases), Docker client stalled on cleanup, interrupted. Layering (11) and test-quality (5) offenses reproduced identically on detached exact dev; no baseline changes. OpenAPI fingerprint and paths byte-identical to dev; py_compile and scoped hooks passed. Ruff I001 identical on Evaluations_DB.py in dev. Bandit 68 vs 29 with zero errors, delta exclusively 39 pytest assertion B101 reports, no production increase. Full snapshot 95 ms vs generation-only 101 ms per 1000 local reads. ADR-304 proposed. Publication held until release checks pass; no PR, queue or original draft changes.
2026-12-13: Rebased PR 1 on verified dev 22dfbd96c3, resolving only the two ADR indexes. Independent review of 865393fcc0 found that migration discovery rejected the new SQLite reservation ledger and the stale-reader race paused an empty read. Both reproduced RED. Exclude only the local reservation table, keeping grants and unknown-table rejection; seed and verify the committed FREE snapshot before checking the newer PREMIUM grant. Independent re-review of the fixes found no remaining blockers. Evaluation and migration-tool tests 85 passed, no skips. Release fixture group: basic SQLite and both endpoint cases passed, 15 PostgreSQL setup errors (local server closed connection, Docker unresponsive). Repository gates 95 passed, 4 failed: both DB import checks, layering and test-quality diagnostics matched detached exact dev. Post-fix Evaluations quality scan flagged only the unchanged webhook test. OpenAPI JSON and TS exports byte-identical to dev. All 11 touched Python files compiled. Ruff I001 on Evaluations_DB.py identical to dev. Bandit 72 vs 29, zero errors, only delta 43 pytest assertions (B101); no new production findings. Stage 4 held pending working PostgreSQL fixture and green release checks. No gate, original draft, queue or publication changes.
2026-12-13: Renumbered PR 1 tracking after open PR #4938 also used 16345. ADR required: yes. Docs/ADR/321-evaluations-config-generation-and-worker-ownership.md records SQLite reservation and worker ownership; proposed number 304 collided with open PR #5043. No change to the decision.
2026-12-13: Rebased onto dev 5ff754fa07459c13b03d075d25fd23a3c0850104. All seven patches equal by range-diff. Independent whole-branch review of a1fcc0723617a9d05452915957ba230b61495f31: no blockers. Docker Desktop restored; 18/18 migration CLI, dual-backend and endpoint tests passed including 15 formerly blocked PostgreSQL cases. 85/85 evaluation and migration-tool tests passed. Zero skips. Fresh OpenAPI fingerprint and paths byte-identical to dev. HTTP patch guard, embedding self-test and call graph, backend compile passed. Broader plan: 95 passed and four failed; exact detached dev produced identical diagnostics for DB loading imports, Sync contracts, layering and test-quality. These checks are outside the dev backend workflow; no baseline changes. Post-review change: directly assert expired-token rejection before supersession (RED on isolated in-memory mutation removing expiry check, GREEN 7/7 generation suite). Scoped quality scan still flags only the inherited webhook test. Ruff I001 on Evaluations_DB.py inherited. Bandit 73 vs 29 on exact dev, zero errors, only 44 additional B101 test assertions. No production difference after release run. Proposed ADR-321 source and mirror identical; local backlog uniqueness passed. Original #3696 untouched. Stage 4 remains open.
PR #5088 integration review. The old task number also belongs to queued #5066. The proposed decision cited earlier as ADR-321 also conflicts with #5077 and moves to Docs/ADR/323-evaluations-config-generation-and-worker-ownership.md. The decision and verification holds remain unchanged.
PR #5088 Separated the initial committed read from the optional lazy entitlement renewal. 26 tests passed with the local cl100k_base cache and network guard enabled. The incoming #5125 checks passed on Python 3.12 with mypy 1.20.1 and Ruff 0.15.10. Bandit was clean on the correction. No architecture decision changes.
Integrated c56e1e7fdd7 into #5088. Both ADR indexes add the original proposed ADR-323 row without altering the surrounding decisions. All 26 scoped tests passed using the offline tokenizer. No new Ruff, mypy or non-assertion Bandit findings. The four release checks still fail on the same test quality, imports and layering diagnostics as untouched dev. Keep this draft on hold for the release gates and independent review.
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
