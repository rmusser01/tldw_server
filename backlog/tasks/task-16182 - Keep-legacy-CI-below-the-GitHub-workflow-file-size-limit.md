---
id: TASK-16182
title: Keep legacy CI below the GitHub workflow file size limit
status: In Progress
labels:
- ci
- github-actions
references:
- https://github.com/rmusser01/tldw_server/pull/4572
- Docs/ADR/096-tiered-development-and-release-ci.md
- Docs/ADR/106-dev-pr-sanity-only.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
GitHub Actions rejects .github/workflows/ci.yml before creating jobs when it exceeds the 500 KiB workflow file limit. The first dev zero-job push started at 512253 bytes; the previous head was 511818 bytes. Restore startup without changing CI coverage or routing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The legacy workflow stays below the GitHub file size limit and a CI contract test detects a regression.
- [x] #2 All parsed workflow jobs, shard rows, triggers, permissions and release outputs are unchanged.
- [x] #3 The repair is published as a separate draft PR without merge or auto-merge.
- [x] #4 Assign the five files reported by hosted shard coverage to exactly one appropriate legacy shard in each platform matrix, without changing skip or baseline rules.
- [ ] #5 Dispatch and verify full legacy CI on the updated draft PR head.
- [x] #6 Fix and regress the webhook pytest plugin, Config bare-CR validation, and Claims INI-to-provider failures observed in full legacy run 48862657128.
- [x] #7 Exercise the Usage SQLite upgrade from a canonical version-103 database, without bypassing the production migrations.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No new ADR: the existing dev and release qualification policies remain unchanged. The first GitHub zero-job push (48232018982) crossed from 511818 to 512253 bytes; 48755318724 also created zero jobs at 523426 bytes. Shared YAML data reduces ci.yml to 354751 bytes; all 26 parsed jobs and top-level settings are identical. Independent review moved the real-file size assertion into the required dev workflow contract suite instead of advisory actionlint. It rejects the exact base and 512001 bytes, accepts the repair and 512000 bytes. Exact required contract suite: 451 passed locally. Broader validation of the initial repair found one unchanged and independently reproduced Admin coverage failure (four missing shard assignments). Pinned actionlint, scoped Ruff, Bandit baseline comparison, diff checks and ordinary pre-commit passed. Published as draft PR #4572; no merge or auto-merge.
Follow-up authorized: hosted full release dispatch 48842977428 on 0e02a93c3e started correctly; shard coverage job 150187674759 failed with five unassigned files (four Admin and Notes trash purge), reproducible with the unchanged dev workflow. Plan: add explicit paths to their existing shards, validate all six matrices and the five files, then push and run the same full release route. No architecture, CI routing, baseline, or merge-policy change.
Shard follow-up adds the five guard-reported files and the single Admin E2E Jobs SLA fixture node exposed by the exact coverage contract. Each has exactly one owner in each of six matrices; removing these path additions yields parsed workflow equality with 0e02a93c3e. Size 356380 bytes, zero newly unassigned files, 610 workflow contract tests and 51 focused tests passed (the latter on Python 3.12, exit 0). Pinned actionlint and diff checks passed; no Python source changed, so no new Bandit scope. Separate failures in the earlier run (Windows missing fcntl and macOS plugin-isolation assertion) are not modified by these path assignments.
Follow-up authorized for macOS legacy failures: reproduce the six failing nodes; use the shared AuthNZ fixture bridge, reject unrepresentable carriage returns before publishing edited INI, and exercise the current Claims reconciliation path from the loaded INI. Validate the changed tests and rerun the full release suite on the new PR head. No ADR change: existing CI tiers and product contracts are unchanged.
MacOS follow-up: the webhook leaf uses the shared AuthNZ fixture bridge; mixed AuthNZ/webhook collection passed. Admin import and section edit reject bare CR before INI or rollback publication, preserving LF, CRLF, and raw restore. The INI provider test now drives real claim reconciliation against explicitly isolated SQLite and resets the actual Google adapter config cache. Local focused checks: 59 passed, one Windows-only skip, then all four provider cases passed after the reviewed SQLite isolation refinement. Ruff, scoped Bandit (no new findings), git diff, and shard coverage (new_uncovered=0) passed. Independent review cleared. Prior legacy run has additional out-of-scope Setup and Usage failures; leave whole-run acceptance unchecked pending exact-head evidence.
Usage follow-up: legacy core-setup-usage failed in migration 113 because the test inserted a version-103 ledger row but omitted the real prior AuthNZ schema, including the MCP profile table. Build the starting database by applying canonical migrations through 103; verify migration 104, the remaining upgrade and replay. No production migration, schema contracts, CI routing or ADR changes.
Usage regression: the original fixture failed with no such table in migration 113; the canonical version-103 starting point, explicit 104 transition and repeated latest upgrade passed all 5 affected BYOK Usage tests with legacy test flags on macOS. Ruff, scoped Bandit and repository pre-commit passed. Wider local tests were interrupted, not counted. Full hosted qualification remains open.
Backlog review reproduced missing shard assignments on unmodified dev 394d76138b. The manuscript migration from #4575 and Admin dependency health route from #4584 lack full-suite coverage. Assign them beside existing schema and dependency cases, then check the workflow contracts and run both modules. Docs/ADR/096-tiered-development-and-release-ci.md and Docs/ADR/106-dev-pr-sanity-only.md apply. No change to gate policy, permissions or test limits.
The full CI inventory after restoring Admin and Writing exposed 14 more omissions across eight areas. Use Helper_Scripts/ci/check_shard_coverage.py for the complete list. Add these cases to existing shards and include the Workspace quick-note DB test in the exact ownership contract. Keep all thresholds and ignore files unchanged.
The restored suites exposed twelve existing failures in research wait recovery on dev. Reuse the reviewed fixture correction from #4641 at 59ebf83127 for that file. It starts at an active approval checkpoint and records the workflow identifier supplied by the actual adapter. Assertions, retry semantics and production code remain unchanged.
All 457 tests passed across the sixteen restored modules and both CI contract suites. Coverage checked 6,368 files and found zero new omissions without changing either exclusion list. Workflow size 360,172 bytes. Ruff clean, with no new Bandit findings on the changed tests. Hosted qualification pending.
Rebased draft #5114 on dev e14aca566ab. Both missing matrix assignments pass on the combined revision. Reproduced test_every_moved_endpoint_file_still_enables_e2e on both dev and the rebased draft. Restored the browser gate for the seven moved Chat modules under TASK-13950.20 by adding their exact paths. Kept the trigger policy and tests intact. All 353 CI contract and classifier tests and 22 Workflow checkpoint cases passed with SQLite and PostgreSQL. Across 6,381 test files, no new shard omissions. Ruff passed and formatting differences match the base. No new non-assert Bandit findings. ADR-096 and ADR-106 cover the existing routing policy. No full release run or promotion.
Rebased #5114 on 9bc1d2a7924. The sixteen missing test assignments, Quick Note assertion and Workflow fixture correction are now in dev. Preserved the current YAML anchors and matrix without duplicating any assignments. Remaining changes are seven Chat browser triggers and five download-artifact pins. All 581 contract tests passed. The shard check covered 6,443 test files with zero new omissions. Ruff and Bandit passed.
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
