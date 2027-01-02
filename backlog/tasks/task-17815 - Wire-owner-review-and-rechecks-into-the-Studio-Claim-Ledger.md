---
id: TASK-17815
title: Wire owner review and rechecks into the Studio Claim Ledger
status: Done
labels:
- frontend
- studio
dependencies:
- TASK-17814
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue Phase 2B of TASK-16534 using the owner endpoints from TASK-17814. Preserve read-only diagnostics and avoid persisting private state.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Write failing owner review, recheck and stale evidence tests before implementation.
- [x] #2 Bind interactive reviews, history, full and targeted rechecks to the active saved version and verified account. Keep stale and unauthorized content private.
- [x] #3 Verify the full Research Workspace route on desktop and mobile in Playwright and update the guide.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check. ADR required: no new ADR. Docs/ADR/359-workspace-claim-review-authority.md governs owner decisions and evidence. ADR-145, ADR-165 and ADR-166 govern native Studio state and history. Plan in Docs/Design/research-workspace-claim-review.md.
Plan. Test scoped transport, stale UI and browser flows first. Then wire existing native identity guards, history and Jobs polling. Finish with both viewport tests, regressions and docs.
Tests first. The initial 11 owner Vitest cases failed on the read-only ledger. Additional failing cases covered whole-output review state, retired sessions, missing decision provenance and a delayed server read after local source removal. The native Playwright fixture follows the workspace notes search path and accepts the Studio tab count.
Reused the scoped Studio file access and native artifact identity guards, background proxy, verifier labels, existing ledger and filters. The live state stays in memory. Confirmation precedes model work. Stale or unauthorized responses cannot show cached passages, history or review controls. See Docs/Guides/Research_Workspace_Claim_Ledger.md.
Verified 125 Vitest checks in 8 files with the normal timeouts, including 15 new cases. All 4 full-route Chromium workflows passed on desktop 1440 x 900 and mobile 360 x 800. Real Next.js UI and intercepted API responses, no paid verification or live Jobs stack. ESLint clean, zero TypeScript diagnostics on eight changed files, 87 Markdown links and anchors checked. Project-venv Bandit ran on touched directories and found zero eligible Python files. No blocked checks.
Branch review 2026-12-23 (Fable): the ledger screen findings are fixed, each with a test that failed first. A background read keeps typed text, focus and scroll place, an unclear answer keeps the last list with a notice, a refused check names its reason, focus follows the row that was changed, and the saved-table ledger is hidden only when the server switch is off.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Wired all six owner endpoints into Studio. Owners can review, reopen, inspect history and request full or single-row rechecks. Freshness, native version and account checks keep those actions separate from the original read-only report and whole-output review. Worksheet export remains in Phase 2C.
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
