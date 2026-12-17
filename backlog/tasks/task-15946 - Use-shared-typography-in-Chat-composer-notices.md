---
id: TASK-15946
title: Use shared typography in Chat composer notices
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
Continue N25 in GitHub #3132 by replacing fixed 10 and 11 px text sizes in the active Chat composer notices. Use the shared caption and uppercase section-label tokens.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Composer notice text, badges, and actions use the shared caption token, and uppercase headings use the section-label token.
- [x] #2 Representative notices follow theme type settings and remain usable at narrow widths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This uses the existing caption and label tokens within the current Chat composer notice component.
Verified against dev at 4ccfc943be. All 104 targeted composer notice and toolbar tests passed. Chromium at 360 px verified captions and section labels, including badges, actions and context updates, at the default 12 px and 11 px and at 14 px and 13 px in both clients. WebUI typechecking passed. Shared UI typechecking reported the same 12 existing diagnostics as the pristine baseline. Scoped ESLint reported the two existing warnings on line 214, matching dev. git diff --check passed. Bandit reported zero Python lines in the touched TypeScript scope.
Pull request: https://github.com/rmusser01/tldw_server/pull/4041
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replaced 24 fixed pixel font sizes in Chat composer notices with the shared caption or section-label token. Added a regression test for Compare notice headings, model badges, actions and context updates.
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
