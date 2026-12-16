---
id: TASK-15956
title: Use shared typography in the Chat attachment summary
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
Continue N25 in GitHub #3132 by applying shared type roles to the composer attachment summary and compact web page chips.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The Attachments heading uses the shared uppercase label role. Counts, file details, compact web page chips, warnings, and actions use the shared caption role.
- [x] #2 The summary remains readable with larger type in narrow panels. File and context actions keep working.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This applies existing typography roles to the composer attachment summary and its compact page chip.
Based on remote dev at c67eebfaaf. The typography regression assertion failed on the fixed heading size before implementation. All 54 focused tests in four suites passed. Chromium verified 36 cases covering WebUI and extension styles, default and enlarged type, and collapsed, read-only, and editable layouts. Compact page chips with long titles fit the available row width at 288 and 608 px. WebUI typechecking, extension compilation, scoped ESLint, and diff checks passed. Shared UI typecheck and product-state diagnostics matched dev. Bandit found zero Python lines in the touched TypeScript scope.
Pull request: https://github.com/rmusser01/tldw_server/pull/4080
Rebased #4080 onto b517cdabd3. Kept ID-keyed multi-image staging, removal and vision mismatch recovery. Seven tests across attachment summary and staging suites passed, including ordered cold reopen and warning actions. ESLint passed without warnings. No Python files changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied the shared label to the Attachments heading and shared caption typography to counts, file details, warnings, actions, and compact page chips. Capped compact chip width to keep long titles inside narrow rows.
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
