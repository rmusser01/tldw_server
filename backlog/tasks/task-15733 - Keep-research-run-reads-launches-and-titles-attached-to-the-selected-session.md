---
id: TASK-15733
title: Keep research run reads, launches and titles attached to the selected session
status: Done
labels:
- webui
- research
references:
- TASK-15723.202
- TASK-15723.203
- TASK-15723.204
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the research-console audit findings TASK-15723.202, TASK-15723.203 and TASK-15723.204. Delayed artifacts or trust details can render in another selected run, repeated submission can create duplicate runs, and a linked run outside the recent page takes its title from an unrelated row.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Delayed bundle, artifact and trust completions or errors cannot change a newer selection, including after returning to the same run id.
- [x] #2 Two immediate manual submissions start one run and show pending feedback. A failed create retains the question for retry, a later deliberate launch succeeds, and deep-link autorun remains functional.
- [x] #3 A run opened beyond the recent page shows its own selected id and details, including while the detail is pending or unavailable.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Each visit owns its artifact, bundle, and trust reads. Late successes, failures and completion flags from a previous visit are ignored, including A to B to A. Manual submission and URL autorun share an in-flight launch guard. The title lookup uses the existing owner-scoped research list with limit=1 and session_id when the selected run is outside the recent page. Refresh retries failed linked titles. ADR required: no. ADR-007 preserves the specialized research console, and its existing backend contract supports the change.
Verification on origin/dev 0cb8fe10. The 28 original console and client tests passed before edits. New tests reproduced obsolete content, unhandled read rejections, duplicate submissions, unrelated titles, and failed linked-title recovery before their fixes. Five focused WebUI suites passed 50 tests, touched-file ESLint and scoped TypeScript passed, and two related backend tests passed. A FastAPI/SQLite probe populated 25 recent runs plus a distinct older run, recovered exactly its question, and confirmed another owner receives no filtered row. Bandit does not parse the four changed TypeScript files. No Python code changed.
The full WebUI command with three workers and first-failure bail stopped after 2,412 passes on the unchanged VNAssetsWorkbench trusted memory receipt recovery case (5 s timeout). Running that case against the original dev VN component and test reproduced the same timeout; the two file hashes matched. The remaining full-suite files were unverified.
A full rerun of the unchanged VNAssetsWorkbench file passed 255 of 257. Both the account-switch and server-switch variants of the memory-receipt case timed out individually against the matching dev sources.
Implementation and verification are available in PR https://github.com/rmusser01/tldw_server/pull/3747 against dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The research console shows content for the active visit, fences duplicate launches until completion, and shows the correct question on a direct link outside recent history. Failed reads and launches can be retried without selecting another run. The separate SSE reconnection finding remains tracked in TASK-15723.205.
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
