---
id: TASK-16564
title: Resolve backend regressions in the dev to main 0.1.48 comparison
status: Done
labels:
- ci
- backend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Land the shared Python repairs from the release investigation on dev and fix inherited static failures before refreshing PR #5884.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Preserve behavior with regression tests for confirmed runtime defects.
- [x] #2 Check the backend static comparison against both main and dev without weakening gates.
- [x] #3 Verify affected tests and document checks before merging into dev.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No new ADR. Apply ADR-324 and keep release evidence and version changes on the promotion branch. The comparison at 63567b25bdc found 936 mypy groups and 183 Ruff groups across 642 files, all unchanged from the dev cutoff.
First cleanup batch brings the ACP, workspace, Drive, LSP and study repairs to dev with their tests, cleans obsolete suppressions and sorts imports. Version and release records stay on #5884. The Watchlists log-path regression reproduced separately, then all 48 Watchlists API tests passed. LSP tests passed 135 with 5 skips. Two architecture tests exceed inherited database ceilings. An independent measurement against origin/dev found identical counts.
The requester explicitly waived the local Change summary for this dev cleanup. Full local comparison against main now passes Ruff (5,351 files) and mypy (2,180 files) and the suppression guard. Independent review identified stale endpoint import references used by tests. Notes auto-title reproduced AttributeError. Restore module identity for the two legacy imports and capture the other targets from their owning modules. Main also enforces architecture checks that exceed dev ceilings. Resolve these before refreshing #5884. Persona WebSocket, live API and suppression guard tests passed 230 cases.
The isolated dev workflow passed 117 architecture tests and zero new Ruff or mypy findings across 946 and 755 files respectively with two missing stub packages supplied. Supported-version OpenAPI fingerprint and path union pass unchanged. The 229-case and 32-case reruns both pass. Prompt Studio completion now explicitly receives its provider success check. Remaining main-only architecture failures, PostgreSQL workspace checks, and the #5884 research workspace parity failure are tracked separately in the plan.
Renumbered for #5890 because the earlier #5887 had already registered the previous ID. No change to the promotion scope or outstanding verification.
The requester authorized fixing the inherited import and size regressions in code without raising limits, including transaction and startup boundaries, service dependencies, and lazy quota bindings with lifecycle checks. Reproduced the Studio-first discussion failure and restored a single-use, workspace-scoped handoff. Workspace 122 unit and 3 parity checks passed, alongside 8 mobile layout and 2 onboarding cases. Watchlists Chromium passed after confirming cancellation, and the parser and scale tests passed 4 and 61 cases. Notes passed 72 cases with explicit async plugin loading. Shared lint over 6,983 files and full typecheck passed after making the test verify the store exists. ADR required: no. Existing ADR-324 and ADR-325 govern.
No limit increases. Extracted pure Sync wire helpers and retained compatibility exports. Database imports of Sync contracts dropped from 85 to 37 and runtime Sync imports remain zero. Separated transactions from startup wiring and bound lazy quota providers with singleton teardown and fresh Sync coverage. Verified 133 startup and quota cases, 21 production startup cases with the worktree packages pinned, 669 moodboard and wire checks, 33 Reading checks, 90 Jobs and moderation checks and 238 Chat and RAG checks. Restored the privacy harness using the production guarded websocket. All 147 offline guard cases passed. Remote container execution and a fresh CodeQL scan remain pending.
Both isolation and production comparisons have zero new Ruff or mypy findings (dev 1,115 and 840 files, main 5,427 and 2,235). All 117 isolated dev static tests passed. The final OpenAPI export is byte-identical to dev at 2,394 paths and 3,635 schemas. Bandit compared 808 original files with 848 changed files, with no scan errors. Production findings dropped from 130 to 128. The bookmark UUID seed moved with its original query. New test assertions account for the B101 increases. A separate scan of the final recovery shim and wire validators was clean. Superpowers review caught a missing documented recovery import, a missing Calendar extension route and gaps in Studio handoff coverage. Red tests reproduced both missing entry points. The focused recovery and wire rerun passed 673 tests. Node 20 passed 496 shared UI and 40 WebUI tests, plus overlapping Calendar, Studio and capture reruns of 21, 87 and 215. Full and strict TypeScript, admin typecheck, cycle checks and shared lint passed. Web lint reported 198 warnings and no errors. Docker and hosted CodeQL results remain CI checks. No waiver of technical checks. The broader backend contract suite passed 2806 tests with two skips. All seven patches replayed unchanged onto #5009.
Reconciled #5890 with dev through #5185 (9ea46a18ee9). Keep #5012 credentials at execution time, ACP metadata-only reads, upstream PDF ownership and retained-original quota scans. Verify that only storage operations validate the backend. Fixed the undefined upload spool and duplicate note signature reported by the static comparison. The focused suites passed 379 and 65 cases respectively. Independent Superpowers review of the rebase found no further integration issues. Rebuilt the two conflicting ratchets with --tighten on current dev and verified no increases in shared entries against either baseline. No new ADR required. Existing architecture and release gates remain in effect.
Reproduced three inherited endpoint patch count violations for privileges, setup and sharing. Share one frozen clock for both snapshot collision tests, use setup modules directly and supply the fake AuthNZ pool to the real sharing repository. All 74 focused tests passed including the endpoint ratchet. All existing assertions and limits remain. The preceding integration passed the OpenAPI fingerprint and path comparison, Ruff and mypy against dev with no new findings, and a focused nine-file Bandit comparison with zero findings or errors.
The full contract run exposed two failures alongside 2,805 passes and two skips. Reproduced and fixed endpoint fixture drift, then documented ACP_WEBHOOK_MAX_PER_MINUTE with its sliding window, default and HTTP 429 behavior. The environment guard passed. Synchronized the generated pages with current dev documentation. Check strict MkDocs on the committed pages.
All 14 tests in the two previously failing contract modules passed together. Strict MkDocs then found two unpublished reference targets in ADRs 295 and 304 alongside 232 passing documentation and webhook cases. Both files exist in dev. Follow the existing ADR link convention for those two references and regenerate the published copies without changing decision text.
Reconciled #5188 and #5189 through dev 9ea275df0bf. Preserved the upstream reminder service byte for byte and dropped only the null guard for its deleted loop. Reproduced 8 SQLite and PostgreSQL failures in the new manual-edit cases and updated the watermark lookup to use message_store. Reproduced endpoint patch growth in Reading, Notifications and Slides. Shared function-scoped log fixtures and used the Slides storage, media and RAG collaborators without changing limits or assertions. Integration rerun 186 passed. Endpoint checks and affected fixtures 59 passed, including the previously failing ratchet. Other ratchets passed. Ruff and mypy reported no regressions over 1120 and 839 files before the test adjustments, staged Ruff passed all four tests, and Bandit matched the existing findings with no new issues. Independent Superpowers review covered the rebase and test repairs while Qodo was out of credits. ADR required: no. These changes align tests with existing ownership boundaries and preserve upstream production behavior.
Rebased through #5852 (fdd7a3a70b2). Retained the upstream fake-timer test for two polls and the subsequent stop. All 401 VN asset UI tests and the published file-list check passed. The function-size check found two VN generation methods at 302 and 306 lines. Shared the frozen prompt projection at claim and publication, preserving all five required keys and cast metadata. Added a guest snapshot regression. All 70 ratchet tests and 83 focused generation tests passed with no raised limits. The initial backend sweep had 359 passes and one Persona WebSocket timeout. All 60 Persona cases passed in isolation, but a delayed-event regression reproduced competing readers. The helper now waits on one reader at a time against the original two-second deadline. All 61 Persona tests passed, with a test log buffer overflow warning after the summary. Ruff and mypy passed on the replay and staged edits. Bandit found zero new issues. Superpowers review cleared the replay and both repairs during the Qodo credit outage. ADR required: no. This preserves existing runtime and test contracts.
Replayed #5890 on dev 47fc44410a9 through #5164. Removed only the obsolete delete result cast. Both Notes deletion methods match upstream exactly, including version conflict handling and cleanup rollback. All 110 tests from seven changed modules passed, including the SQLite and PostgreSQL delete races. Ruff and mypy reported no regressions across 1126 and 839 files. The function-size checks passed. The Collections endpoint patch count exceeded its limit (19 vs 12). Moved scheduler and personalization mocks to their actual services, isolated update activity and verified a single forced sync and activity update without changing limits. The 62 feed and endpoint checks passed, followed by 12 passing checks on the final binding assertions and endpoint limit. Staged Ruff passed and Bandit found no new findings on the five overlaps or the two test edits. Independent Superpowers review cleared the rebase and test changes while Qodo was out of credits. ADR required: no. The cleanup preserves upstream behavior and changes test isolation only.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Restored promotion checks without increasing any limits. Kept transaction, recovery, authentication and quota ownership intact and fixed confirmed frontend and backend regressions. Independent Superpowers review replaced unavailable Qodo. The promotion and regenerated license record are tracked separately under TASK-16558.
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
