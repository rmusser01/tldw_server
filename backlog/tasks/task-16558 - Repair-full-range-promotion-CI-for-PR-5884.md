---
id: TASK-16558
title: Repair full-range promotion CI for PR 5884
status: In Progress
labels:
- release
- ci
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Reproduce main-only failures on the 0.1.48 release branch and resolve them without weakening checks. Re-verify the reviewed release and source records.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Resolve static gate regressions against the main baseline and add coverage for runtime failures.
- [ ] #2 Address review findings and remote CI failures and document the validation results.
- [ ] #3 Confirm the merged promotion and qualification against the actual main tip.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This repair enforces the existing ADR-324 and ADR-335 checks against the full promotion range. Reproduced 191 failing path and rule pairs on Python 3.12 with Ruff 0.17.2 and 190 with the pinned dev tools, including an undefined ACP fallback helper and duplicate flashcard deletion method. Backlog format passed against the actual main baseline. No changes to the gates or protected source.
Requester waived the local Change summary for #5884 and reviewed and approved the exact 0.1.48 record on edad142b8c9. Qodo confirmed billing-blocked on #5884. Superpowers review reproduced a stale attempt race (all six regression cases failed before repair). Re-read both workflow attempts after collecting jobs. All 95 release helper tests passed. Updated the recovery instructions for pre-bumped checkouts. Reproduced clean-index guard no-op and verified committed-range checks. The full Python 3.12 comparison to c786f6fdd819 flagged 2,704 additional mypy diagnostics in 544 files, 272 Ruff findings in 169 files and 1,642 comment findings in 216 files before repairs. These are local results while GitHub is queued.
Reproduced both unsupported-control NameErrors in the sandbox runner. Reused the existing RPC method detector, preserved refusal on hook failure and propagation on cancellation. All 45 focused ACP tests passed. Removed a shadowed flashcard deletion method while retaining the active owner-locked implementation. Verified receipt shape and 36 study pack tests on SQLite and PostgreSQL. Scoped Ruff, mypy and Bandit passed for the ACP and storage modules.
Superpowers re-review confirmed the verifier and recovery fixes. Reproduced raw JSONDecodeError and TypeError on malformed and null study pack receipts. Normalize both on read and replay. Pass terminal values directly to the worker, resolve roots through the existing workspace store, and remove a repeated Drive revision key. These three modules pass the main comparison with Ruff and mypy, 34 focused tests pass, and the two existing Drive Bandit B105 findings are identical to the parent. Expanded release, CI, guard, license and documentation verification passed 476 tests including strict MkDocs.
Reproduced the hosted LSP resolver TypeError, dropped hunk metadata on snapshots including unterminated lines, whitespace selection of the wrong trust source, and misparsed SQL deletions. Fixed these and corrected an initial protocol check which rejected real backend subsets. Superpowers re-review clear. With opt-in LSP checks, 279 passed and 2 pylsp tests skipped (executable unavailable). All eight changed Python files passed Ruff. The five production modules passed mypy and Bandit. Approved record and protected paths unchanged from edad142b8c9. Full comparison against main is still open.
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
