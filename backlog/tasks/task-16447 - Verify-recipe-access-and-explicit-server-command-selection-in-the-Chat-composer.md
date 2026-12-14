---
id: TASK-16447
title: Verify recipe access and explicit server command selection in the Chat composer
status: In Progress
labels:
- chat
- testing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review PR #5065 after #5048. The composer test assumes /time is selected by typing /ti despite competing local commands. Confirm the selection before pressing Enter and retain the request-content assertions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify which command is active and explicitly select the server option with the keyboard.
- [x] #2 Verify empty-draft recipe access, focus, and prompt actions alongside the slash commands.
- [x] #3 Listed server commands send their arguments unchanged on first submit. Unknown commands still require a second Enter.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PR https://github.com/rmusser01/tldw_server/pull/5065. Reproduced the failure on dev 22dfbd96c3 and c6eb491ca9. ADR assessment: test coverage for existing local-first selection, no new architecture decision.
On dev the selected /ti option was /steer. After explicitly selecting /time, the composer showed /time UTC but sent zero requests. The parser classifies a listed server command with no local action as unknown. Plan: reproduce the selection and submission separately, honor listed server commands, then check the existing unknown-command and local dispatch behavior.
Local follow-up after #5065 entered the queue. TASK-16432 was taken concurrently by #5066. Confirmed with a paginated inventory of 466 open PRs. /time only bypasses the unknown-command prompt when listed by the current server with no local handler. Keyboard selection and one unchanged completion passed.
Reproduced the incorrect selection and missing dispatch separately. Updated the tests to check the selected option, the exact draft, one completion, local command order and unknown confirmation. 636 checks passed across 25 suites including both menu entry points, empty draft, focus, role-play, command dispatch and unknown confirmation. ESLint had no errors and no findings on changed lines. No Python changed for Bandit. This is a separate follow-up to #5065. Awaiting that merge before publication.
Freed TASK-16434 for PR #5073. Verified the command repair against 47 queued branches in an isolated combined run. All 1594 tests in the expanded 76 UI suites passed. Publish after #5065 lands.
The queued Web Scraping work in #5103 allocated TASK-16438 before this follow-up could be published. The local Chat repair now uses TASK-16444. Publication remains contingent on #5065 landing.
The backend CI work in #5125 allocated TASK-16444 before this follow-up could be published. The local Chat repair now uses TASK-16447. Publication remains contingent on #5065 landing.
Follow-up to merged #5065. Rebased on dev 938ad3d84e with identical range-diff. All 636 tests passed across 25 shared UI suites, including one request for /time UTC and separate confirmation for unknown commands. ESLint found zero errors or warnings in the three touched TypeScript files. React ref and icon prop warnings remain in the test harness. Existing behavior restored, no docs or architecture rule changed. No Python changes for Bandit. No native extension or live provider run.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The composer passes through a listed server command only when no local handler exists. An unrecognized command still requires confirmation. The keyboard test checks selection before submitting /time UTC.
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
