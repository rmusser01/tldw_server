---
id: TASK-15951
title: Use shared typography in the Notes Dock and task notices
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 by using the shared caption token in Notes Dock tags and editor status messages and the regular and compact task activity notices.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Dock tags, status feedback and task activity text and actions follow the shared caption size.
- [x] #2 Representative Dock and task notice text remains usable in narrow and wider layouts.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This uses the existing caption token in the shared Dock and task activity components. Archive preview typography overlaps the #3724 preview change.
Verified on remote dev at 5dddf221ab. Three regression cases failed on missing caption tokens before implementation. All 113 focused Dock, Notes, and task ownership tests passed afterward. Chromium first reproduced clipping in the compact task summary and action row at the 360 px minimum Dock width. After enabling wrapping, actual rendered Dock and editor notice fixtures fit at 360 and 640 px using 12 and 14 px captions in both clients. WebUI typechecking, git diff --check, and the Impeccable scan passed. Shared UI typechecking, scoped ESLint, and the product-state verifier matched existing dev diagnostics. Bandit scanned zero Python lines in the touched TypeScript scope. The Dock panel changes merged cleanly with the checked head of PR #3724.
Pull request: https://github.com/rmusser01/tldw_server/pull/4056
Rebased #4056 onto f77d29e79b. Kept the current warning palette, multi-source tooltip and dismiss-all progress state while allowing long summaries and actions to wrap. All 73 tests in 11 suites passed. ESLint reported 13 warnings and no errors. No Python files changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replaced ten fixed font sizes in Dock tags, editor status text, and compact and regular task activity notices. Long summary text and the Inspect and Dismiss actions wrap in narrow space.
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
