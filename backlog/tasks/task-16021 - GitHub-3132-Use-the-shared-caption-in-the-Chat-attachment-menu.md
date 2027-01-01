---
id: TASK-16021
title: 'GitHub #3132: Use the shared caption in the Chat attachment menu'
status: Done
labels:
- frontend
- typography
- accessibility
- github
references:
- https://github.com/rmusser01/tldw_server/issues/3132
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
N25 uses one type scale in Chat and Notes. The document attachment action in the full Chat composer shows the supported formats in an arbitrary 10 px size. Use the shared 12 px caption token for that helper.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The Attach document action presents its supported formats with the shared caption style.
- [x] #2 The ordinary attachment menu still opens and runs the document action, with the existing localized formats hint visible.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No new ADR is needed. Docs/ADR/098-advisory-ui-design-drift-reporting.md governs the advisory scale checks. See IMPLEMENTATION_PLAN_issue_3132_attachment_caption.md.
The focused regression reproduced the old 10 px class. All 33 tests in five suites passed. Chromium at 390 px and 1440 px measured the 12 px caption and verified that Attach document opens the file chooser. Scoped ESLint matched four existing warnings and TypeScript matched all 12 dev diagnostics. The diff contains no Python for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use the shared caption for the document formats listed in the Chat attachment menu. The regression covers the existing upload action, format hint and Search & Context entry.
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
