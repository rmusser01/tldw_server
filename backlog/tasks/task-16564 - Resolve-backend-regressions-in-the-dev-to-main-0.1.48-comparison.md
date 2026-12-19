---
id: TASK-16564
title: Resolve backend regressions in the dev to main 0.1.48 comparison
status: In Progress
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
- [ ] #1 Preserve behavior with regression tests for confirmed runtime defects.
- [ ] #2 Check the backend static comparison against both main and dev without weakening gates.
- [ ] #3 Verify affected tests and document checks before merging into dev.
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
