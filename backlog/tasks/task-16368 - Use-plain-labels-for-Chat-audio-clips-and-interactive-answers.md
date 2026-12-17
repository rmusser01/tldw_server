---
id: TASK-16368
title: Use plain labels for Chat audio clips and interactive answers
status: Done
labels:
- frontend
- chat
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4214
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the #3132 Q14 glossary terms to the Chat Audio clips action and the interactive-answer composer toggle.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The side-panel action and drawer use Audio clips, and the bulk-clear prompt identifies saved chat audio.
- [x] #2 The composer announces and displays Interactive answer and explains what it does in plain language.
- [x] #3 English fallback and extension locale messages agree, and the existing request and audio behavior tests pass.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No new ADR. This applies established terminology through the existing locale keys. All 161 focused Chat tests passed and the five extension messages match the shared English locale. Scoped ESLint reproduced the existing warnings and shared typecheck reproduced the 12 existing dev diagnostics. Bandit found no Python in the touched scope. The Chromium smoke run timed out loading /chat before reaching the label assertion.
Renumbered from TASK-16006 during review of #4214 to avoid a task collision on dev under ADR-084.
Rebased #4214 onto a5128547dd. Fixed the reproduced browser smoke failure by opening Tools before locating Interactive answer. Chromium verified the button and tooltip. 111 UI tests passed. All five extension and shared locale messages agree. ESLint reported 88 warnings and no errors. No Python files changed. TASK-16006 became TASK-16368.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied Audio clips and Interactive answer to the Chat controls, active indicator, audio confirmation, and English locale messages.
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
