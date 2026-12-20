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
Additional failures on 63567b25bdc included Windows log compaction and concurrent writers, CRLF input, a symlink loop, missing PostgreSQL tool probes and an order-dependent configuration fixture. Repair those cases separately from the armed dev queue entry. Four frontend coverage shard failures overlap the repaired Vitest files. The two obsolete PR runs already had failures and were cancelled to release runner capacity. The refreshed commit must qualify from scratch.
The old Windows CRLF test and copied snapshot assumptions reproduced. The fallback log lock also lost the first event under simulated Windows access denial. Retry only Windows EACCES at sidecar creation within the existing deadline, never a write. Non-finite values fall back to the existing five seconds. Preserve access-denied errors for audio and accept the Windows symlink-loop equivalent of ELOOP. Restore probes now verify psql and offline archive listing as well as dump and restore. Isolate the auth parser from inherited credentials. Config plus backup passed 857 tests with one skip. The 490-case final platform run passed with 11 isolated-only skips. The production browser timed out on the old Search Server tab. A controlled rerun reached the Web Search monogram and traced a separate guarded localhost probe to the shipped Ollama address. Apply ADR-148 with a named, isolated fixture on 127.0.0.1:11434 for WebUI only. Confirm the neighboring port and ordinary backend remain denied. No new ADR or limits. Full rebuilt isolation gates and native platform CI remain pending.
The isolated rerun on b74d6a8450c passed inventory, default and opt-in backend scenarios, shipped setup, production WebUI, extension worker and content script. Production Bandit, diff ratchets, WebUI typecheck and targeted ESLint passed. The requester paused the promotion for a cutoff decision. The dev cleanup entered the queue as #5890, with both required checks green at 3d10fca0177. The release branch remains at 63567b25bdc. This local snapshot changes 53 of the 9,266 protected frontend files against the approved record. Regenerate the release inventory and obtain fresh review for the selected cutoff. Native Windows and refreshed main checks remain outstanding.
The requester chose the merge of #5890 as the development cutoff. Verified 8a6cbe10c831899127e898f14d7be6a874b02057 on dev with parents 1fe2e0aac4e and 696155d9e70 and identical tree to the latter. Main remains c786f6fdd819. Applied the tested Persona hook and bytearray corrections, then the platform and WebUI fixes from 5111dd1b544. Record protected files from this new committed source before preparing promotion metadata. The earlier approval covered only the previous record. ADR required: no. Existing controls and the previous grants remain in effect.
Refreshed #5884 from the exact #5890 merge. Verified all 9,267 protected blobs at bd63ba80506376990bafe9c7a77e408fcceafca4. Manifest digest 4b66414911c3ca72e232a5d77bacf69faf5ae4587505d4e651d7b6da7cb5385e. Superpowers review cleared the repairs, inventory, grant, source and verification implementation. Clarified the existing remote tag behavior during verification. The 365 platform and regression tests passed. Main-range Ruff passed across 5,620 files. The full comment guard found eight unreasoned suppressions. Removed six unused exception silences and documented the PyMuPDF availability probe and the test-only pool. Verified the Python syntax trees are identical and scoped Ruff and the staged guard passed. Required hosted checks and review of this new record are pending.
Qualification at the frozen cutoff reproduced three architecture failures and three mypy regression groups. Kept limits intact. Shared the original Persona claim encoding in a dependency-free helper with compatibility tests, used the existing VN lazy storage binding, extracted the worker cancellation recheck, distinguished the durable SQLite handoff ID and removed two obsolete cachetools typing ignores. Removed six redundant lint suppressions and explained two necessary ones. Independent review found no outstanding issues in the refresh. The rerun passed 106 architecture and Backlog checks and 153 focused runtime tests. Full main comparisons passed Ruff on 5,621 files, mypy on 2,309 files and the suppression guard. Production Bandit was clean. A separate test scan flagged the new pytest assertion as B101. The platform suite passed 365 tests, database, billing and media checks passed 55, and release, licensing, workflows and docs passed 466 including strict MkDocs. A clean git archive at 185612e6066 produced a wheel and sdist that passed Twine and the backend-only artifact check. Await remote qualification and fresh human review of the 9,267-file record.
At cf28a16280a the extension lane failed on an ambiguous Retry run and the main security lane timed out at 81%. Reproduced 13 security failures and traced a recurring one-second teardown delay to reset_singletons creating a ChaCha runtime only to discard it. Keep the existing async drain, restore the MCP prerequisites in mock schemas, bind PTY access to the authenticated admin, and verify provider CLI and subprocess imports. The 183 focused cases, 33 reset and thread checks, 25 worker and PTY checks, provider smoke and SIGTERM tests passed. All 14 Watchlists cases passed with current UI, upload and evidence fixtures. Production Bandit reported zero findings or errors, Ruff and mypy passed on the staged delta and 58 architecture checks passed. Independent review found no blocking issues. Corrected both review nits on PTY wording and SIGTERM handler isolation. The serial security rerun and separate tenant isolation checks are still in progress. No workflow, threshold or policy exceptions changed. ADR required: no.
The untouched full serial security lane now exits 0 with 5,285 passes and one existing aiosqlite InterfaceError availability skip in 672.40 seconds. Main UI shard 8 then failed on 17 Watchlists locale contracts. Reproduced 17 failures and 35 passes before editing. Added 19 missing messages in each of 17 non-English Watchlists catalogs without changing any existing keys or the contract. Node 20 Vitest passed all 1,383 Watchlists cases in 170 files. Addressed independent language review notes on terminology, Korean numbering and single selections. The final translation contract passed all 52 checks at the CI timeout. No behavior or workflow changes. The protected record must be refreshed. The separate RLS and test-quality gates still require work.

After the locale fixes, 178 release, licensing, Backlog and documentation checks passed with source verification enabled. The independent release review matched all 9,267 protected files, the three legal hashes and the six required notices.

Strengthened eleven tests across ten files to verify response details, retained data, absent queued deletions and an accepted sync cursor in addition to HTTP or envelope status. All 28 selected cases passed, including the five E2E cases. Independent review found no blockers. The full test quality check still fails with 42 new or worse entries, down from 52, with no status-only increases remaining. No thresholds, fixtures or scanner rules changed. Tenant isolation and fresh release record approval remain open.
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
